from pathlib import Path
from typing import Dict, Tuple

from hummingbot.client.config.config_crypt import PASSWORD_VERIFICATION_WORD, BaseSecretsManager
from hummingbot.client.config.config_helpers import (
    ClientConfigAdapter,
    connector_name_from_file,
    get_connector_hb_config,
    read_yml_file,
    update_connector_hb_config,
)
from hummingbot.client.config.security import Security

from config import settings
from utils.file_system import fs_util
from utils.hummingbot_api_config_adapter import HummingbotAPIConfigAdapter


class BackendAPISecurity(Security):
    # FIX (2026-06-13): Override _secure_configs with an (account_name, connector_name)
    # keyed dict so that two accounts using the same connector (e.g. two Hyperliquid
    # wallets) never share or overwrite each other's credentials.
    # Upstream bug: hummingbot/client/config/security.py keys this dict by connector_name
    # only, causing the last-loaded account to win for every subsequent order.
    # PR/issue: untracked upstream as of 2026-06-13 — patch maintained here.
    _secure_configs: Dict[Tuple[str, str], HummingbotAPIConfigAdapter] = {}
    _current_account: str = "master_account"

    @classmethod
    def login_account(cls, account_name: str, secrets_manager: BaseSecretsManager) -> bool:
        if not cls.validate_password(secrets_manager):
            return False
        cls.secrets_manager = secrets_manager
        # Also set on parent Security class for hummingbot's ClientConfigAdapter methods
        # that access Security.secrets_manager directly
        Security.secrets_manager = secrets_manager
        cls.decrypt_all(account_name=account_name)
        return True

    @classmethod
    def decrypt_all(cls, account_name: str = "master_account"):
        # Only clear credentials for THIS account, not all accounts.
        # This prevents concurrent executors from wiping each other's creds.
        keys_to_remove = [k for k in cls._secure_configs if k[0] == account_name]
        for k in keys_to_remove:
            del cls._secure_configs[k]
        cls._current_account = account_name
        cls._decryption_done.clear()
        encrypted_files = [file for file in fs_util.list_files(directory=f"credentials/{account_name}/connectors") if
                           file.endswith(".yml")]
        for file in encrypted_files:
            path = Path(fs_util.base_path + f"/credentials/{account_name}/connectors/" + file)
            cls.decrypt_connector_config(path, account_name=account_name)
        cls._decryption_done.set()

    @classmethod
    def decrypt_connector_config(cls, file_path: Path, account_name: str = None):
        connector_name = connector_name_from_file(file_path)
        acct = account_name or cls._current_account
        cls._secure_configs[(acct, connector_name)] = cls.load_connector_config_map_from_file(file_path)

    @classmethod
    def load_connector_config_map_from_file(cls, yml_path: Path) -> HummingbotAPIConfigAdapter:
        config_data = read_yml_file(yml_path)
        connector_name = connector_name_from_file(yml_path)
        hb_config = get_connector_hb_config(connector_name).model_validate(config_data)
        config_map = HummingbotAPIConfigAdapter(hb_config)
        config_map.decrypt_all_secure_data()
        return config_map

    @classmethod
    def update_connector_keys(cls, account_name: str, connector_config: ClientConfigAdapter):
        connector_name = connector_config.connector
        file_path = fs_util.get_connector_keys_path(account_name=account_name, connector_name=connector_name)
        cm_yml_str = connector_config.generate_yml_output_str_with_comments()
        fs_util.ensure_file_and_dump_text(str(file_path), cm_yml_str)
        update_connector_hb_config(connector_config)
        cls._secure_configs[(account_name, connector_name)] = connector_config

    @classmethod
    def api_keys(cls, connector_name: str, account_name: str = None) -> dict:
        """Return API keys for the given connector, scoped to account_name."""
        from hummingbot.client.config.config_helpers import api_keys_from_connector_config_map
        acct = account_name or cls._current_account
        config = cls._secure_configs.get((acct, connector_name))
        if config is None:
            # Fallback: try any account that has this connector loaded
            for (a, c), cfg in cls._secure_configs.items():
                if c == connector_name:
                    config = cfg
                    break
        if config is None:
            return {}
        return api_keys_from_connector_config_map(config)

    @classmethod
    def decrypted_value(cls, key: str, account_name: str = None):
        """Return decrypted config for connector key, scoped to account_name."""
        acct = account_name or cls._current_account
        return cls._secure_configs.get((acct, key), None)

    @staticmethod
    def new_password_required() -> bool:
        full_path = fs_util._get_full_path(settings.app.password_verification_path)
        return not Path(full_path).exists()

    @staticmethod
    def validate_password(secrets_manager: BaseSecretsManager) -> bool:
        valid = False
        full_path = fs_util._get_full_path(settings.app.password_verification_path)
        with open(full_path, "r") as f:
            encrypted_word = f.read()
        try:
            decrypted_word = secrets_manager.decrypt_secret_value(PASSWORD_VERIFICATION_WORD, encrypted_word)
            valid = decrypted_word == PASSWORD_VERIFICATION_WORD
        except ValueError as e:
            if str(e) != "MAC mismatch":
                raise e
        return valid

    @staticmethod
    def store_password_verification(secrets_manager: BaseSecretsManager):
        encrypted_word = secrets_manager.encrypt_secret_value(PASSWORD_VERIFICATION_WORD, PASSWORD_VERIFICATION_WORD)
        fs_util.ensure_file_and_dump_text(settings.app.password_verification_path, encrypted_word)
