# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + u/v + v/u + minimum(a,b)/(free_cpu+free_ram) + abs(a-b)/(free_cpu+free_ram))
