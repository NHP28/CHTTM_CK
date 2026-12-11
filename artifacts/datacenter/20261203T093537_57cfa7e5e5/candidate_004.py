# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((3.43245)*(u/v+v/u)+(2.57018)*(a+b)+(1.90715)*(a-b)*(a-b)+(1.04144)*u*v+(-1.08464)*(u-v)*(u-v))
