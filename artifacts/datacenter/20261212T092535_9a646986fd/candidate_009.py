# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + minimum(u, v) * 0.5 + abs(u - v) + 0.5 * (a * b) / (cpu * ram + 1e-9) - 0.4 * (minimum(a, b) / (maximum(a, b) + 1e-9)) + 0.25 * (a * b) / (free_cpu * free_ram + 1e-9) + 0.15 * (maximum(u, v) - minimum(u, v)))
