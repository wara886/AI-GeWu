# CPC Concentrator Design Note

## Scope

This note defines a small, auditable non-imaging optics calculation used by
the AGI-Saber research workflow. It is not a substitute for optical simulation
or a manufactured-system tolerance analysis.

CPC stands for **Compound Parabolic Concentrator**（复合抛物面聚光器）. It is
a non-imaging concentrator designed to accept rays within a specified angular
range instead of forming an image.

## Ideal concentration limit

For a lossless, rotationally symmetric concentrator in air, conservation of
etendue gives the ideal maximum area concentration ratio

```text
Cmax = 1 / sin(theta_a)^2
```

where `theta_a` is the acceptance half-angle. The angle must be converted from
degrees to radians before it is passed to a numerical sine function.

The relation is an upper bound. A smaller acceptance half-angle permits a
higher ideal concentration ratio, while a larger field of acceptance reduces
that limit.

## Assumptions and engineering use

- The refractive index on the input side is approximately 1 (air).
- The concentrator is treated as rotationally symmetric and passive.
- Absorption, surface scattering, slope error, truncation, and assembly
  tolerance are ignored in the ideal calculation.
- Real optical efficiency and achievable concentration must be validated with
  ray tracing, material data, and tolerance analysis.

For a first design comparison, calculate `Cmax` at acceptance half-angles of
10, 20, and 30 degrees. The expected ideal values are approximately 33.1634,
8.5486, and 4.0000 respectively.
