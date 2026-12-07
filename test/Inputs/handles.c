// Parameters passed straight to Windows API calls take the API's types
// (HANDLE); a function that returns an API result takes its type (BOOL).
typedef void *HANDLE;
typedef int BOOL;
__declspec(dllimport) BOOL __stdcall SetEvent(HANDLE h);
__declspec(dllimport) BOOL __stdcall CloseHandle(HANDLE h);
__declspec(noinline) int signal_twice(HANDLE a, HANDLE b) {
  SetEvent(a);
  return SetEvent(b) + 1;
}
__declspec(noinline) BOOL close_both(HANDLE a, HANDLE b) {
  CloseHandle(a);
  return CloseHandle(b);
}
int mainCRTStartup(void) {
  return signal_twice((HANDLE)1, (HANDLE)2) + close_both((HANDLE)3, (HANDLE)4);
}
