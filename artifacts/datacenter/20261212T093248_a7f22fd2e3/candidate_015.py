# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + 0.5 * minimum(u, v) + abs(u - v) + 0.5 * (a * b) / ((a + b) * (a + b) + 1e-9) + 0.5 * (u * v) / (u + v + 1e-9) + 0.4 * (u + v) / (maximum(u, v) + minimum(u, v) + 1e-9) - 0.3 * minimum(a, b) / (free_cpu + free_ram + 1e-9))
