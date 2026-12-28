# CLI
This is a basic cli example using the comic localizer, it uses yaml files for configuration ,see [example_config.yaml](./example_config.yaml). You can also use [your own plugins](../config/README.md#add-your-own-plugin).

## Install
```bash
uv sync
```

## Usage
```bash
python main.py -f ./some_file.png -c ./some_config.yaml -o ./some_output_destination
```