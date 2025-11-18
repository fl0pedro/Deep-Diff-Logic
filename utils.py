import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial, reduce
from operator import mul

layer_shape = (2, 2000) # extra small
tau = 10 # 1/0.1
# we ignore beta for categorical.

input_shape = (28, 28, 1)
input_size = reduce(mul, input_shape)
output_size = 10
op_num = 16
fan_in_out = 2

key = jr.PRNGKey(0)
keys = jr.split(key, layer_shape[0]*2)

# typical (Xavier/He) initializations aren't useful here
permutations = jnp.stack([jr.permutation(i, layer_shape[1]) for i in keys], dtype=jnp.uint16)
permutations = permutations.reshape(*layer_shape, 2)

@jax.vmap
@partial(jax.vmap, in_axes=(0, None))
def get_indices(px, pys):
    return jnp.stack([pys[px], pys[px+1 % pys.size]])

indices = get_indices(*permutations.transpose(2, 0, 1))

def accuracy(logits, labels):
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)

def inc_mean(mean, x, n):
    return x if mean is None else (mean * (n-1)  +  x)  /  n
