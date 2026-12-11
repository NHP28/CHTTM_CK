# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.95993)*(u/v+v/u)+(1.00000)*(a+b)+(-0.60414)*(a-b)*(a-b))
