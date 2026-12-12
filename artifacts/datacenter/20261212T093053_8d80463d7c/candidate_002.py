# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + u/v + v/u) + (minimum(a, b) - maximum(a, b)) / (abs(a) + abs(b) + 1) - 0.5 * abs(u - v) / (u + v + 1)
