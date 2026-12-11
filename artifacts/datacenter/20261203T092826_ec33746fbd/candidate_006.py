# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.00000)*(a+b)+(0.02233)*(a-b)*(a-b)+(-2.24112)*a*b+(-1.04669)*u*v+(-1.28378)*(u-v)*(u-v))
