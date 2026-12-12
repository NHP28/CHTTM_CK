# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + 2 * abs(u - v) + 0.5 * minimum(u, v) + 0.5 * (a / (b + 1e-9) + b / (a + 1e-9)))
