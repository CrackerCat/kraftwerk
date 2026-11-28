configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(HEBER_TEST_DEPENDS heber-opt heber-flagcheck heber-lift heber-difftest)

add_lit_testsuite(check-heber "Running the Heber regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${HEBER_TEST_DEPENDS}
)
