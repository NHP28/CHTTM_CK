# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((0.18076)*(u+v)+(-3.41690)*(u/v+v/u)+(-1.81374)*a*b+(-0.24814)*u*v+(4.81466)*(u-v)*(u-v)+(0.37376)*1/(a+b+0.001))
