import jax
import jax.numpy as jnp
import jax.random as jr
import tensorflow as tf
import tensorflow_datasets as tfds
from functools import partial
from jax import nn
import optax
from optax.losses import softmax_cross_entropy_with_integer_labels as loss_fn
from optax import adam
from tqdm import tqdm
from utils import output_size, tau, indices, layer_shape, op_num, accuracy, inc_mean

epochs = 20
dataloader, info = tfds.load(
    "mnist", 
    split="train", 
    batch_size=100, 
    data_dir="/tmp/mnist_data", 
    as_supervised=True, 
    with_info=True
)
dataloader = dataloader.map(lambda x, y: (tf.cast(x, tf.float32)/255., y))
dataloader = tfds.as_numpy(dataloader)

key = jr.PRNGKey(1)
weights = jr.normal(key, (layer_shape[0], layer_shape[1], op_num), dtype=jnp.float32)

operators = [
    lambda a, b: 0,
    lambda a, b: a*b,
    lambda a, b: (1-b)*a,
    lambda a, b: a,
    lambda a, b: (1-a)*b,
    lambda a, b: b,
    lambda a, b: (1-a*b)*(a+b),
    lambda a, b: 1-(1-a)*(1-b),
    lambda a, b: (1-a)*(1-b),
    lambda a, b: a*(1-b)+(1-a)*b, # 1-(1-a)*b,
    lambda a, b: 1-b,
    lambda a, b: a+(1-b), # 1-(1-b)*a, # err
    lambda a, b: 1-a,
    lambda a, b: 1-a+a*b, # err
    lambda a, b: 1-a*b,
    lambda a, b: 1
]

@jax.vmap
def apply_softmax_operators(x, ws):
    ops_res = jnp.stack([op(*x) for op in operators])
    return ws@ops_res

@partial(jax.vmap, in_axes=(0, None, None))
def model(x, weights, indices):
    weights = nn.softmax(weights)

    x = x.reshape(-1)

    def layer(x, xs):
        weight, index = xs
        return apply_softmax_operators(x[index % x.size], weight), None

    # input has different shape so we do this before scanning
    x, _ = layer(x, (weights[0], indices[0]))
    x, _ = jax.lax.scan(layer, x, (weights[1:], indices[1:]))
    x = x.reshape(output_size, -1)
    return jnp.sum(x, axis=1) / tau

@jax.jit
def update(batch, weights, indices, state):
    def loss_and_output(weights):
        inputs, labels = batch
        outputs = model(inputs, weights, indices)
        return loss_fn(outputs, labels).mean(), outputs
    
    (loss, outputs), grads = jax.value_and_grad(loss_and_output, has_aux=True)(weights)
    updates, state = optimizer.update(grads, state, weights)
    weights = optax.apply_updates(weights, updates)
    return loss, outputs, weights, state

def uint4to8(x):
    x = x.astype(jnp.uint8)
    half_bytes = jnp.unpackbits(x).reshape(-1, 8)[:,-4:]
    full_bytes = half_bytes.reshape(-1, 8)
    return jnp.packbits(full_bytes, axis=-1).reshape(-1)

if __name__ == "__main__":
    optimizer = adam(0.01)

    state = optimizer.init(weights)

    for epoch in range(epochs):
        local_loss = None
        local_acc = None
        for i, batch in (t:=tqdm(enumerate(dataloader), total=len(dataloader))):
            loss, outputs, weights, opt_state = update(batch, weights, indices, state)
            acc = accuracy(outputs, batch[1])

            local_loss = inc_mean(local_loss, loss, i+1)
            local_acc = inc_mean(local_acc, acc, i+1)
            t.set_description(f"{epoch=}, loss={local_loss:,}, acc={local_acc:.2%}")

    weights = jnp.argmax(weights, axis=-1)
    with open("weights.npy", "wb") as f:
        jnp.save(f, jax.vmap(uint4to8)(weights))

