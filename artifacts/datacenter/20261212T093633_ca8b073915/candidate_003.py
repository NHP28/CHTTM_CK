# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u, v) + abs(u - v) + u*v + 1/(a + b + 1) + (u + v)/(a + b + 1) + (a - b)*(a - b)/((a + b + 1)*(a + b + 1)))
