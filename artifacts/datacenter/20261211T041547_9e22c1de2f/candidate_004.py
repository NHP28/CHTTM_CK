# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return maximum(0, (1 - u) * (1 - v) - 0.001 * (maximum(0, a) + maximum(0, b)) / (maximum(cpu, 1e-9) + maximum(ram, 1e-9)))
