// Calls through GOT slots (-fno-plt) for import naming (test/Lift/imports.test).
int puts(const char *);

int greet(void) { return puts("hi") + 1; }
int tail(void) { return puts("bye"); }
