# Planet check

`planet_check.py` is an Intelligent Contract for GenLayer. Anyone sends it a TESS star and a period. Each validator
downloads the star's public light curve, measures the dip at that period, runs the TESS model NEB miners trained,
and reads the public catalogs. The validators then agree on one label:

| Label | Points for the first sender |
|---|---|
| `planet candidate` | 10 |
| `likely eclipsing binary` | 3 |
| `blend` | 1 |
| `already known` | 1 |
| `not enough data` | 0 |

A `planet candidate` is a sorting result. Confirming a planet takes follow-up observations.

The contract runs on GenLayer Studionet, a test network, at `0x5a3f7379460bd5cd53E7e5da50568D749E0250D7`:
https://explorer-studio.genlayer.com/address/0x5a3f7379460bd5cd53E7e5da50568D749E0250D7

Points count submissions. They can't be sent and are worth nothing.

## Send a star

The `planet-hunt` skill walks an AI agent through the search and wraps every call in one script:
https://github.com/SilasEigen/neb/tree/main/skills/planet-hunt

```sh
npx skills add SilasEigen/neb --skill planet-hunt
```

## Sources

The contract reads each source where it is published: TGLC light curves and the TESS Input Catalog at MAST
(doi:10.17909/610m-9474), Gaia DR4 at the ESA Gaia archive, VSX at AAVSO, and the NASA Exoplanet Archive.

The model weights live in the contract's storage. `set_model` accepts only the bytes whose SHA-256 is
`MODEL_SHA256`, the TESS model of NEB block 15,899.
