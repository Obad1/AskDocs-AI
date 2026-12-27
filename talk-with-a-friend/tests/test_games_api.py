from fastapi import FastAPI
from fastapi.testclient import TestClient

from games import router

app = FastAPI()
app.include_router(router)


def test_round_secrecy_replay_and_end():
    with TestClient(app) as client:
        created = client.post('/api/games')
        assert created.status_code == 201
        game = created.json()
        route = '/api/games/' + game['gameId']
        host = {'Authorization': 'Bearer ' + game['token']}
        assert client.get(route).status_code == 404
        assert client.post(route + '/join', headers=host, json={'code':game['code']}).status_code == 409
        assert client.post(route + '/answer', headers=host, json={'round':0,'choice':0}).status_code == 409
        guest_result = client.post(route + '/join', json={'code':game['code']})
        assert guest_result.status_code == 200
        guest = {'Authorization': 'Bearer ' + guest_result.json()['token']}
        assert client.post(route + '/join', json={'code':game['code']}).status_code == 404

        for handle in (host, guest):
            assert 'reveal' not in client.get(route, headers=handle).json()
        host_pick = client.post(route + '/answer', headers=host, json={'round':0,'choice':0})
        assert host_pick.status_code == 200
        assert 'reveal' not in host_pick.json()
        guest_view = client.get(route, headers=guest).json()
        assert set(guest_view) == {'role','joined','answered','round','roundCount','question','choices'}
        assert guest_view['answered'] is False
        assert client.post(route + '/answer', headers=host, json={'round':0,'choice':1}).status_code == 409
        assert client.post(route + '/answer', headers=guest, json={'round':0,'choice':True}).status_code == 422

        guest_pick = client.post(route + '/answer', headers=guest, json={'round':0,'choice':1})
        assert guest_pick.json()['reveal']['guest'] == "Live music at night"
        assert client.get(route, headers=host).json()['reveal'] == guest_pick.json()['reveal']
        assert client.post(route + '/next', headers=guest, json={'round':0}).status_code == 403
        advanced = client.post(route + '/next', headers=host, json={'round':0})
        assert advanced.status_code == 200 and advanced.json()['round'] == 1
        assert 'reveal' not in client.get(route, headers=guest).json()
        assert client.post(route + '/answer', headers=guest, json={'round':0,'choice':1}).status_code == 409
        assert client.delete(route).status_code == 404
        assert client.delete(route, headers=guest).json() == {'closed':True}
        assert client.get(route, headers=host).status_code == 404
