# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(0.6 * maximum(u, v) + 0.4 * minimum(u, v) + 0.35 * abs(u - v) + 0.45 * (a * b) / (cpu * ram + 1e-9) - 0.4 * (minimum(a, b) / (maximum(a, b) + 1e-9)) + 0.25 * (minimum(a, b) / (free_cpu + free_ram + 1e-9)) - 0.2 * (abs(a - b) / (free_cpu + free_ram + 1e-9)))
