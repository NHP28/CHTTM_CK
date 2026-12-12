# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + abs(u - v) + u*v + (u + v)/(a + b + 1) + abs(a - b)/(a + b + 1) + 1/(free_cpu + free_ram + 1))
