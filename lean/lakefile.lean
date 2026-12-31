import Lake
open Lake DSL

package acdso_formal where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib AcdsoFormal where
  srcDir := "."

@[default_target]
lean_lib LeanML where
  srcDir := "."

@[default_target]
lean_lib LeanMLTests where
  srcDir := "."

@[default_target]
lean_exe acdso_astro_cert where
  root := `AcdsoFormal.AstroCertMain
