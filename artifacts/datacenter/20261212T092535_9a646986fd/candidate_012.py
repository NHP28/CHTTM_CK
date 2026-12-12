# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(0.6 * maximum(u, v) + 0.25 * minimum(u, v) + 0.15 * abs(u - v) + 0.4 * (a * b) / (cpu * ram + 1e-9) - 0.5 * (minimum(a, b) / (maximum(a, b) + 1e-9)) + 0.2 * (minimum(a, b) / (free_cpu + free_ram + 1e-9)) - 0.1 * (abs(a - b) / (free_cpu + free_ram + 1e-9)))
