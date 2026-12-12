# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + maximum(u, v)/minimum(u, v) + minimum(a, b)/maximum(a, b) + abs(u - v))
