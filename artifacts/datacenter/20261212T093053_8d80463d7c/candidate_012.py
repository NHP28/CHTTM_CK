# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + minimum(u, v) + maximum(u, v) + abs(u - v) + abs(a) / (free_cpu + 1) + abs(b) / (free_ram + 1))
