import random
def random_colors(N, seed=1337):
    rnd = random.Random(seed)
    return [(rnd.random(), rnd.random(), rnd.random()) for _ in range(N)]
