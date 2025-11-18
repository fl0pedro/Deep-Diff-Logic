import jax
import jax.numpy as jnp
import jax.random as jr
import tensorflow_datasets as tfds
from functools import partial, reduce
from operator import mul
from jax import nn
import optax
from optax.losses import softmax_cross_entropy_with_integer_labels as loss_fn
from optax import adam
from tqdm import tqdm

epochs = 50
layer_shape = (2, 1000) # extra small
tau = 10 # 1/0.1
# we ignore beta for categorical.

train_dl, info = tfds.load(
    "mnist", 
    split="train", 
    batch_size=100, 
    data_dir="/tmp/mnist_data", 
    as_supervised=True, 
    with_info=True
)
train_dl = tfds.as_numpy(train_dl)

test_dl = tfds.load(
    "mnist",
    split="test",
    batch_size=50,
    data_dir="/tmp/mnist_data",
    as_supervised=True,
    with_info=False
)
test_dl = tfds.as_numpy(test_dl)

input_shape = info.features["image"].shape # mnist: (28, 28, 1)
input_size = reduce(mul, input_shape)
output_size = info.features["label"].num_classes # mnist: 10

operators = [ # jax already converts real to bool operations depending on input dtype (change a-b's though)
    lambda a, b: 0,
    lambda a, b: a*b,
    lambda a, b: (1-b)*a,
    lambda a, b: a,
    lambda a, b: (1-a)*b,
    lambda a, b: b,
    lambda a, b: (1-a*b)*(a+b),
    lambda a, b: 1-(1-a)*(1-b),
    lambda a, b: (1-a)*(1-b),
    lambda a, b: 1-(1-a)*b,
    lambda a, b: 1-b,
    lambda a, b: 1-(1-b)*a,
    lambda a, b: 1-a,
    lambda a, b: 1-a+a*b,
    lambda a, b: 1-a*b,
    lambda a, b: 1
]
op_num = len(operators)

@jax.vmap
@jax.jit
def apply_softmax_operators(x, ws):
    # jax.lax.switch looks promising, but I don't know enough...
    if ws.size == 1:
        return operators[ws](*x)
    return sum(w*op(*x) for w, op in zip(ws, operators))
            
fan_in_out = 2

key = jr.PRNGKey(0)
keys = jr.split(key, layer_shape[0]*2+1)

weights = jr.normal(keys[0], (layer_shape[0], layer_shape[1], op_num), dtype=jnp.float32)
positions = jnp.stack([jr.permutation(i, layer_shape[1]) for i in keys[1:]], dtype=jnp.uint16)
positions = positions.reshape(*layer_shape, 2)

# typical (Xavier/He) initializations aren't useful here

@partial(jax.vmap, in_axes=(0, None, None))
@jax.jit
def model(x, weights, positions):
    if weights.ndim == 3:
        x = jnp.array(x, dtype=jnp.float32)
        weights = nn.softmax(weights)
    else:
        x = jnp.array(x, dtype=jnp.bool)

    x = x.reshape(-1)

    def layer(x, xs):
        weight, position = xs
        return apply_softmax_operators(x[position % x.size], weight), None

    # input has different shape so we do this before scanning
    x, _ = layer(x, (weights[0], positions[0]))
    x, _ = jax.lax.scan(layer, x, (weights[1:], positions[1:]))
    t = [sum(x[i:i*len(x)//output_size]/tau) for i in range(output_size)]
    return jnp.array(t)

optimizer = adam(0.01)

@jax.jit
def update(batch, weights, positions, state):
    def loss_and_output(weights):
        inputs, labels = batch
        outputs = model(inputs, weights, positions)
        return loss_fn(outputs, labels).mean(), outputs
    
    (loss, outputs), grads = jax.value_and_grad(loss_and_output, has_aux=True)(weights)
    updates, state = optimizer.update(grads, state, weights)
    weights = optax.apply_updates(weights, updates)
    return loss, outputs, weights, state

state = optimizer.init(weights)

def accuracy(logits, labels):
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)

def inc_mean(mean, x, n):
    return x if mean is None else (mean * (n-1)  +  x)  /  n

for epoch in range(epochs):
    local_loss = None
    local_acc = None
    for i, batch in (t:=tqdm(enumerate(train_dl), total=len(train_dl))):
        loss, outputs, weights, opt_state = update(batch, weights, positions, state)
        acc = accuracy(outputs, batch[1])

        local_loss = inc_mean(local_loss, loss, i+1)
        local_acc = inc_mean(local_acc, acc, i+1)
        t.set_description(f"{epoch=}, loss={local_loss:,}, acc={local_acc:.2%}")

with open("weights.npy", "wb") as f:
    jnp.save(f, weights)

local_loss = None
local_acc = None
for i, batch in (t:=tqdm(enumerate(test_dl), total=len(test_dl))):
    inputs, labels = batch
    outputs = model(inputs, weights, positions)
    loss = loss_fn(outputs, labels).mean()
    acc = accuracy(outputs, labels)

    local_loss = inc_mean(local_loss, loss, i+1)
    local_acc = inc_mean(local_acc, acc, i+1)
    t.set_description(f"test, loss={local_loss:,}, acc={local_acc:.2%}")

