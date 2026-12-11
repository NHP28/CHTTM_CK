# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.47253)*(u/v+v/u)+(1.00000)*(a+b)+(1.04144)*u*v)
