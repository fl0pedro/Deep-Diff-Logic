import os
os.environ["JAX_ENABLE_X64"] = "true"

import jax
import jax.numpy as jnp
import tensorflow_datasets as tfds
from optax.losses import softmax_cross_entropy_with_integer_labels as loss_fn
from tqdm import tqdm
from utils import output_size, tau, indices, accuracy, inc_mean
import timeit

dataloader = tfds.load(
    "mnist",
    split="test",
    batch_size=64,
    data_dir="/tmp/mnist_data",
    as_supervised=True,
    with_info=False
)
dataloader = dataloader.map(lambda x, y: (x>0, y))
dataloader = tfds.as_numpy(dataloader)

operators = [
    lambda a, b: jnp.zeros_like(a), # False
    lambda a, b: a&b,
    lambda a, b: a&~b,
    lambda a, b: a,
    lambda a, b: ~a&b,
    lambda a, b: b,
    lambda a, b: a^b,
    lambda a, b: a|b,
    lambda a, b: ~(a|b),
    lambda a, b: ~(a^b),
    lambda a, b: ~b,
    lambda a, b: a|~b,
    lambda a, b: ~a,
    lambda a, b: ~a|b,
    lambda a, b: ~(a&b),
    lambda a, b: jnp.ones_like(a) # True
]

def pack_bools_into_uint64(x):
    x = x.astype(jnp.uint64)
    powers = 1 << jnp.arange(64, dtype=jnp.uint64)
    return jnp.sum(powers*x.T, axis=1)

def unpack_bools_from_uint64(x):
    powers = 1 << jnp.arange(64, dtype=jnp.uint64)
    x = (x[:, None] & powers) > 0
    return x.astype(jnp.uint64)

@jax.vmap
def apply_softmax_operators(x, wi):
    wi = wi.astype(jnp.int8) # weird behavior...
    return jax.lax.switch(wi, operators, x[0], x[1])

@jax.jit
def model(x, weights, indices, test=False):
    b = x.shape[0]
    if b < 64:
        x = jnp.pad(x, (0, 64-b))
    x = x.reshape(64, -1)
    x = pack_bools_into_uint64(x)
    def layer(x, xs):
        weight, index = xs
        return apply_softmax_operators(x[index % x.size], weight), None

    # input has different shape so we do this before scanning
    x, _ = layer(x, (weights[0], indices[0])) # input has a different shape, i.e., dynamic
    x, _ = jax.lax.scan(layer, x, (weights[1:], indices[1:]))

    x = unpack_bools_from_uint64(x).T
    x = x.reshape(64, output_size, -1)[-b:]
    return jnp.sum(x.astype(jnp.float32), axis=2) / tau

def uint8to4(x):
    full_bytes = jnp.unpackbits(x).reshape(-1, 4)
    full_bytes = jnp.pad(full_bytes, ((0, 0), (4, 0)))
    return jnp.packbits(full_bytes, axis=-1).astype(jnp.uint4).reshape(-1)

if __name__ == "__main__":
    with open("weights.npy", "rb") as f:
        weights = jax.vmap(uint8to4)(jnp.load(f))

    local_loss = None
    local_acc = None
    for i, (inputs, labels) in (t:=tqdm(enumerate(dataloader), total=len(dataloader))):
        outputs = model(inputs, weights, indices)
        # for some reason the scores are absolutely shite...
        loss = loss_fn(outputs, labels).mean()
        acc = accuracy(outputs, labels)

        local_loss = inc_mean(local_loss, loss, i+1)
        local_acc = inc_mean(local_acc, acc, i+1)
        t.set_description(f"test, loss={local_loss:,}, acc={local_acc:.2%}")

    n, r = 10, 10
    times = timeit.repeat(lambda: [
                model(inputs, weights, indices) 
                for inputs, outputs in dataloader
            ], number=n, repeat=r)
    times = jnp.array(times)
    print(f"Speed after compilation: batches={n*len(dataloader)/times.mean():,.2f}±{len(dataloader)*times.std():.2f}it/s, images={n*1_000/times.mean():,.2f}±{1_000*times.std():.2f}it/s")
