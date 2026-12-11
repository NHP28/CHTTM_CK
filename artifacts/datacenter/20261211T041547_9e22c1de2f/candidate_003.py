# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return maximum(0, (free_cpu - cpu) / (cpu + 1e-9)) + maximum(0, (free_ram - ram) / (ram + 1e-9)) - 0.001 * (maximum(0, free_cpu - cpu) + maximum(0, free_ram - ram))
