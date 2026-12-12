# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + minimum(u, v) / (maximum(u, v) + 1e-9) + (a * b) / (free_cpu * free_ram + 1e-9) + abs(u - v) / (maximum(u, v) + 1e-9) + minimum(a, b) / (minimum(free_cpu, free_ram) + 1e-9))
