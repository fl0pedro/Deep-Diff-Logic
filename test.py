import jax
import jax.numpy as jnp
import tensorflow_datasets as tfds
from functools import partial
from optax.losses import softmax_cross_entropy_with_integer_labels as loss_fn
from tqdm import tqdm
from utils import output_size, tau, indices, accuracy, inc_mean

dataloader = tfds.load(
    "mnist",
    split="test",
    batch_size=50,
    data_dir="/tmp/mnist_data",
    as_supervised=True,
    with_info=False
)
dataloader = tfds.as_numpy(dataloader)

land = jnp.logical_and
lnot = jnp.logical_not
lor = jnp.logical_or
lxor = jnp.logical_xor

operators = [
    lambda a, b: lor(a, True), # True
    lambda a, b: land(a, b),
    lambda a, b: land(a, lnot(b)),
    lambda a, b: a,
    lambda a, b: land(lnot(a), b),
    lambda a, b: b,
    lambda a, b: lxor(a, b),
    lambda a, b: lor(a, b),
    lambda a, b: lnot(lor(a, b)),
    lambda a, b: lor(a, lnot(b)),
    lambda a, b: lnot(b),
    lambda a, b: lor(lnot(a), b),
    lambda a, b: lnot(a),
    lambda a, b: lor(lnot(a), b),
    lambda a, b: lnot(land(a, b)),
    lambda a, b: land(a, False) # False
]

@jax.vmap
def apply_softmax_operators(x, wi):
    return jax.lax.switch(wi, operators, x[0], x[1])

# TODO use (un)packbits for batching with int64...
@jax.jit
@partial(jax.vmap, in_axes=(0, None, None))
def model(x, weights, indices, test=False):
    x = jnp.array(x, dtype=jnp.bool)
    x = x.reshape(-1)

    def layer(x, xs):
        weight, index = xs
        return apply_softmax_operators(x[index % x.size], weight), None

    # input has different shape so we do this before scanning
    x, _ = layer(x, (weights[0], indices[0])) # input has a different shape, i.e., dynamic
    x, _ = jax.lax.scan(layer, x, (weights[1:], indices[1:]))
    x = x.reshape(output_size, -1)
    return jnp.sum(x.astype(jnp.float32), axis=1) / tau

if __name__ == "__main__":
    with open("weights.npy", "rb") as f:
        weights = jnp.load(f)

    weights = jnp.argmax(weights, axis=-1)
    model(next(iter(dataloader))[0], weights, indices) # warmup

    local_loss = None
    local_acc = None
    for i, batch in (t:=tqdm(enumerate(dataloader), total=len(dataloader))):
        inputs, labels = batch
        outputs = model(inputs, weights, indices)
        loss = loss_fn(outputs, labels).mean()
        acc = accuracy(outputs, labels)

        local_loss = inc_mean(local_loss, loss, i+1)
        local_acc = inc_mean(local_acc, acc, i+1)
        t.set_description(f"test, loss={local_loss:,}, acc={local_acc:.2%}")


