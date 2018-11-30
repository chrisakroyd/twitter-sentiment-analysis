import { connect } from 'react-redux';
import { withRouter } from 'react-router-dom';

// Actions
import { getPrediction, getTweets } from '../actions/compositeActions';
import { setInputText } from '../actions/textInputActions';
import Dashboard from '../components/Dashboard/Dashboard';


const mapStateToProps = state =>
  ({
    activeView: state.appState.activeView,
    tweets: state.tweets,
    activeText: state.activeText,
  });

const mapDispatchToProps = dispatch => ({
  tweetRefresh: () => {
    dispatch(getTweets());
  },
  process: () => {
    console.log('process');
    dispatch(getPrediction());
  },
  setText: (text) => {
    dispatch(setInputText(text));
  },
});

export default withRouter(connect(mapStateToProps, mapDispatchToProps)(Dashboard));
