#ifndef INTOP_COUNTER_H
#define INTOP_COUNTER_H

#include <stdint.h>

/* ===== Intop Counter =====
* This header defines a global counter for integer operations (intops) and a macro to increment it.
* The counter is only active if INTOP_COUNTING is defined, allowing for easy enabling/disabling of 
* intop counting without affecting the rest of the codebase.
* 
* The integer operations that were NOT included are:
*   - loop control operations (e.g., loop variable increments, loop condition checks)
*   - address calculations (e.g., calculating the address of an array element)
*   - setting histogram bins to zero (e.g., hist_clear)
*/

#ifdef INTOP_COUNTING
    extern uint64_t intop_count;
    #define INTOP(n)          (intop_count += (n))
    #define INTOP_RESET()     (intop_count = 0)
    #define INTOP_GET()       (intop_count)
#else
    #define INTOP(n)          ((void)0)
    #define INTOP_RESET()     ((void)0)
    #define INTOP_GET()       (0ULL)
#endif

#endif // INTOP_COUNTER_H