# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-1.32140)*(u+v)+(-3.04827)*(a+b)+(-0.93942)*(a-b)*(a-b)+(-3.33715)*a*b+(1.35955)*u*v+(0.82218)*1/(a+b+0.001))
