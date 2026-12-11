// Stub with the glibc declarations, only to syntax check the Linux code on Windows.
#pragma once
#include <stddef.h>
typedef struct {unsigned long __bits[16];} cpu_set_t;
cpu_set_t *__sched_cpualloc(size_t count);
void __sched_cpufree(cpu_set_t *set);
int __sched_cpucount(size_t setsize, const cpu_set_t *set);
#define CPU_ALLOC(count) __sched_cpualloc(count)
#define CPU_ALLOC_SIZE(count) ((((count) + 63)/64)*8)
#define CPU_FREE(set) __sched_cpufree(set)
#define CPU_ZERO_S(setsize, set) do __builtin_memset(set, 0, setsize); while (0)
#define CPU_COUNT_S(setsize, set) __sched_cpucount(setsize, set)
int sched_getaffinity(int pid, size_t cpusetsize, cpu_set_t *cpuset);
int sched_setaffinity(int pid, size_t cpusetsize, const cpu_set_t *cpuset);
#define CPU_SET_S(cpu, setsize, set) ((void) ((static_cast<size_t>(cpu) < 8*(setsize)) ? ((set)->__bits[(cpu)/64] |= 1UL << ((cpu) % 64)) : 0))
#define CPU_ISSET_S(cpu, setsize, set) ((static_cast<size_t>(cpu) < 8*(setsize)) && (((set)->__bits[(cpu)/64] >> ((cpu) % 64)) & 1UL) != 0)
long sysconf(int name);
#define _SC_NPROCESSORS_ONLN 84
