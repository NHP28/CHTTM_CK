# Interpreted arithmetic program; generated source is for review.
def priority(cpu, ram, free_cpu, free_ram):
    u, v = cpu / free_cpu, ram / free_ram
    a, b = free_cpu - cpu, free_ram - ram
    return -(maximum(u,v) + abs(u - v) + (a*b)/(a+b+1) + (u*v)/(u+v+1) - (minimum(a,b)*minimum(a,b))/(maximum(a,b)+1))
