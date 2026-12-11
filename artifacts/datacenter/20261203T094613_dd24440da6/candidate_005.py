# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-0.32575)*(u/v+v/u)+(1.00000)*(a+b)+(2.24285)*(u-v)*(u-v))
