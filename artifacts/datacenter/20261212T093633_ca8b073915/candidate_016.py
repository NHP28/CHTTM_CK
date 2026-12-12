# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u*v + abs(u - v) + (a + b)/(free_cpu + free_ram + 1) + abs(a - b)/(minimum(a, b) + 1) + minimum(u, v)/(minimum(a, b) + 1) + maximum(a, b)/(a + b + 1))
