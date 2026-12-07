// A function table from an unknown call, called through a slot with two
// arguments; globals in .data and .bss.
struct api { void *pad[3]; long (*fn)(long, long); };
struct api *g_api;
char g_scratch[64];
long g_count = 1;
__attribute__((noinline)) long use_api(struct api *(*get)(void)) {
  struct api *a = get();
  g_api = a;
  if (!a)
    a = g_api;
  if (a)
    return a->fn(0, 0);
  return 0;
}
__attribute__((noinline)) long count_up(void (*fill)(char *, long)) {
  fill(g_scratch, sizeof g_scratch);
  return ++g_count;
}
