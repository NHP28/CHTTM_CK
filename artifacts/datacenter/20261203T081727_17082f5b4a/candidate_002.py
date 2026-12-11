# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.00000)*(u+v)+(0.74582)*(u/v+v/u)+(-0.29739)*(u-v)*(u-v)+(1.35282)*1/(a+b+0.001))
