# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((1.00000)*(u+v)+(1.40224)*(u/v+v/u)+(0.18355)*(a-b)*(a-b)+(2.90716)*a*b)
