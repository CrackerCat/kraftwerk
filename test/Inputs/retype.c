// A record pointer in a temporary (the result of an unknown call): its
// type applied by the user names the fields it is used through.
struct item { int key; int weight; struct item *next; };
struct item *find_item(int key);
__attribute__((noinline)) int score(int key) {
  struct item *p = find_item(key);
  return p->key * p->weight + (p->next != 0);
}
