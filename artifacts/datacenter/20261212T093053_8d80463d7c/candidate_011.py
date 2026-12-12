# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(u + v + u/v + v/u) + 0.5*(minimum(a,b)/(abs(a)+abs(b)+1e-9)) - 0.3*(abs(a-b)/(a+b+1e-9))
