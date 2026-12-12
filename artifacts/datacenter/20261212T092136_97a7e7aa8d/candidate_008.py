# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + minimum(u, v) / (maximum(u, v) + 1e-9) + minimum(a, b) / (maximum(a, b) + 1e-9) + abs(u - v) / (u + v + 1e-9) + (u + v) / (a + b + 1e-9) - minimum(u, v) * minimum(a, b) / (free_cpu + free_ram + 1e-9) - minimum(a, b) / (maximum(u, v) + minimum(a, b) + 1e-9))
