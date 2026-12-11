# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.00000)*(u+v)+(1.00000)*(u/v+v/u)+(-1.04669)*u*v+(-0.44368)*(u-v)*(u-v))
