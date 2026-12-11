# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return maximum(0, 1 - (u + v) / 2) - 0.001 * (a + b) / (cpu + ram + 1e-9)
