# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + 0.5 * minimum(u, v) + 0.5 * abs(u - v) + 0.3 * (u * v) / (u + v + 1e-9) - 0.2 * (a * b) / (free_cpu * free_ram + 1e-9))
