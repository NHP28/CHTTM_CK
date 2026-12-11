# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-1.32140)*(u+v)+(-3.04827)*(a+b)+(-0.93942)*(a-b)*(a-b)+(-1.52342)*a*b+(1.35955)*u*v+(1.78559)*1/(a+b+0.001))
