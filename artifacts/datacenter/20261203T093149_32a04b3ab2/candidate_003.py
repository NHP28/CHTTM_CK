# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -((0.15477)*(a+b)+(0.18895)*(a-b)*(a-b)+(1.95807)*a*b)
