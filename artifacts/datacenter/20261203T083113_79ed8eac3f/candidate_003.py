# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-0.55132)*(u+v)+(1.00000)*(u/v+v/u)+(-4.04827)*(a+b)+(-0.93942)*(a-b)*(a-b))
