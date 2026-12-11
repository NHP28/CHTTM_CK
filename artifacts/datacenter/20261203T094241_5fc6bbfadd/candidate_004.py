# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-2.14064)*(u+v)+(-3.04827)*(a+b)+(-0.93942)*(a-b)*(a-b)+(-1.52342)*a*b+(1.11141)*u*v+(2.57181)*(u-v)*(u-v)+(0.44842)*1/(a+b+0.001))
