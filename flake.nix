{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";

      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          python311
        ];

        env.LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib
          pkgs.zlib
        ];

        shellHook = ''
          if [ ! -d .venv ]; then
            python -m venv .venv
          fi

          source .venv/bin/activate

          pip install --upgrade pip
          pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 torch-xla==2.9.0
        '';
      };
    };
}
