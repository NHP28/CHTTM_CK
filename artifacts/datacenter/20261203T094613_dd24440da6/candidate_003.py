# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((-1.55132)*(u+v)+(-3.04827)*(a+b)+(-0.93942)*(a-b)*(a-b))
